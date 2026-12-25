# NB-SPHERE-ENERGY-01: Nanbeige Recurrent Geometry Tournament — Stage A Apparatus Qualification & Design Report

**Study ID:** `NB-SPHERE-ENERGY-01`
**Isolated Review Branch:** `MoralityLabAI/BPD` → `review/nb-sphere-energy-01` (branched from `origin/main` @ `d48c5360d06aa4918cc0512cb1929973fbf70de4`)
**Study Path:** `research/nb_sphere_energy_01/`
**Evidence Tier:** **`APPARATUS_QUALIFICATION_CPU_FIXTURE_ONLY`** *(real-checkpoint verdict remains **`HOLD` / `UNEVALUATED_DEFERRED`**, inheriting `GAUGE-05` `6352667a` and `BLC-22` `7aa7e7d6` until a separately authorized Stage B run)*
**Compute Spend:** `0 MiB` discrete GPU VRAM, `0` training steps, `\$0.00` paid compute (`54.18s` deterministic CPU fixtures under host background load).
**Sealed Cohort Custody:** All **7 protected BPD reserves** (`nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`, `nc09_fixed12_confirm`, `amm11_128_confirm_roots`) and study-local `nb_sphere_energy_01_sealed_confirm_48` remain **strictly unopened (`accessed = false`)**.

> **Epistemological Scope Statement:** The synthesis of hyperspherical coordinate observations, visit-level constraint-consistency energy diagnostics, and BPD meta-coda scoring is **our experimental hypothesis**, not an established result of any cited upstream paper or checkpoint. A CPU fixture pass qualifies the apparatus and controls only.

---

## 1. Resolved Pinned Sources & Upstream Provenance

All mutable upstream links were resolved to exact immutable revisions **prior to** constructing configurations (recorded in [`configs/upstream_pins.json`](configs/upstream_pins.json)):

### 1.1 BPD Foundation Pins
| Anchor | Pinned Commit & Path | Role in `NB-SPHERE-ENERGY-01` |
|---|---|---|
| **BLC-22** | [`MoralityLabAI/BPD@7aa7e7d6`](https://github.com/MoralityLabAI/BPD/blob/7aa7e7d60e1a580189b1ce409b761715c1e5711e/mechinterp/bpd/experiments/blc22/VERDICT.md) | Frozen `BLC-21` Stagecraft Quad contract, six-architecture XDNA2 NPU baseline, mandatory semantic-equivalence gating, `BLC-17` 72-world seal |
| **GAUGE-05** | [`MoralityLabAI/BPD@6352667a`](https://github.com/MoralityLabAI/BPD/blob/6352667aa22181283794f6631d0a584fad0ed58f/research/bpd_gauge_05/REPORT.md) | Negative calibration confirmation (`HOLD` on both frozen `Nanbeige 4.3-3B` BF16 CPU & `4.2-3B` NPU), terminal confidence dominance, $\mathrm{GL}_{3072}$ invariance $\neq$ reliability, `79%–91%` cross-loop Schur dark revision |
| **NietzscheKey** | [`MoralityLabAI/BPD@d48c5360`](https://github.com/MoralityLabAI/BPD/blob/d48c5360d06aa4918cc0512cb1929973fbf70de4/papers/NietzscheKey/PERSPECTIVAL_TRANSITION_ATLAS.md) | Partial semantic charts with `UNKNOWN` abstention, four separated axes of evidence, Stage A transition taxonomy (`RESOLVE`, `PRESERVE_VALID`, `REINFORCE_WRONG`, `REGRESS`, `UNKNOWN`), five protected reserves |

### 1.2 Upstream Architecture & Energy-Reasoning Pins (Exact Resolved Revisions)
| Source | Exact Resolved Revision | Verified Architectural Facts | Scientific Distinction vs. Our Frozen Observer Arms |
|---|---|---|---|
| **Nanbeige 4.3-3B** | HF [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) · [`config.json`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/1839e48bbb22c1991b1b7ff53122a26d981fc82d/config.json) (`41c25f15`) · `lastModified 2026-12-23T14:50:25Z` | `4,169,800,704` total / `3,149,011,968` non-embed params (`8,339,601,408` BF16 bytes, `0`-byte diff); `22` physical layers × `2` loops = `44` visits, `d=3072`, `48Q/8KV`, `hd=128`, `rope_theta=120M`, `skip_loop_final_norm=false`, `per_loop` KV | Native Euclidean Pre-RMSNorm two-pass baseline (**Arm A**); shared frozen backbone for **Arms A–D** |
| **Dory 1.0-4B** | [`arXiv:2611.03998v1`](https://arxiv.org/abs/2611.03998v1) (`2026-11-02`, Fishman et al.) · HF [`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16@ee517dd3`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/ee517dd388a9b348890ae1e00dacc5eb4d0c750d) (`2026-11-13`) | `3,975,229,440` total / `3,304,009,728` non-embed params (`7,950,458,880` BF16 bytes); `72` sublayers (`I=16, R=40×2, O=16`, `d=2560`), nGPT hypersphere (`ngpt_alpha_init=0.05`, `g_proj`), `last_loop` KV option | Intrinsically normalized hypersphere dynamics. **Arm B** passively projects frozen Euclidean states while retaining radius $r$ separately |
| **nGPT** | [`arXiv:2410.01131v2`](https://arxiv.org/abs/2410.01131v2) (`2025-04-23`, Loshchilov et al.) · GitHub [`NVIDIA/ngpt@ed19eb23`](https://github.com/NVIDIA/ngpt/tree/ed19eb232380d41a9d71024b58d2403937d8f2c9) (`2024-11-19`) | Unit-norm hidden states & weights (`justnorm`), learned eigen LRs `attn_alpha`/`mlp_alpha`, scaling factors `sqk`, `suv`, `sz` | Mathematical foundation for intrinsic hyperspherical learning — explicitly **not** equivalent to normalizing Nanbeige's frozen observations |
| **EBR** | [`arXiv:2611.08977v1`](https://arxiv.org/abs/2611.08977v1) (`2026-11-06`, Chen et al.) · GitHub [`wwillchen/ebr@5036bda8`](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30) (`2026-11-19`) | `2`-layer `256`-d `ScalarEnergy` (`~1.85M` params), `21` microsteps × `4` segments, `grad_cycles=7` 2nd-order backprop, `z <- sphere(rms_norm(z) + noise - alpha * dE/dz)`, SXM exploration | Published evidence is strictly on algorithmic 2D board CSPs (`Sudoku`, `Maze`, `N-Queens`, `Graph Coloring`), **not** mature LLM retrofits. **Arm C** performs `0` inner gradient updates |
| **Dory 2.0-4B** | [NVIDIA Report](https://research.nvidia.com/labs/nemotron/dory2.0/) (`Last-Modified: 2026-12-22 17:47:25 GMT`, HTML SHA-256 `10c3fd0d...`, Ladhak et al.) · HF [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@d6a003a0`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) | `4,116,202,816` total / `3,310,896,448` non-embed params (`155,630,592` loop-cond/adapter params); `52` sublayers (`I=14, R=24×4, O=14`, `23` GDP + `6` FullAttn + `23` `relu2` MLP), adaptive-delta + $(\tau_i, \kappa)$ conditioning, depth distillation | Non-nGPT recurrence comparator informing prospective proposal **`P1`** (distinct from Dory 1.0's nGPT design) |

---

## 2. Executive Summary of Stage A Apparatus Qualification & Negative Findings

1. **Formal & Empirical Separation of Coordinate Changes vs. Model-State Changes (PASS):**
   - Formal LSA dataflow verification ([`receipts/lsa_audit.json`](receipts/lsa_audit.json)) certifies `passive_non_interfering_verified = true` for all four frozen arms (`Arms A–D`) and `false` (`modifies_base_state = true`) for all upstream comparators and prospective proposals (`P1–P4`).
   - Across all `312` evaluated plays (`168` Suite 1 + `144` Suite 2), hidden-state and terminal-logit SHA-256 hashes are **bit-identical across all 4 arms** (`0` mismatches; `flags.writeable = False`).
   - **Gauge Audit (`O(d) × R_+` vs. Non-Orthogonal `GL_d`):** Under `2.75×` radial scaling + orthogonal rotation, Arm B's raw spherical angle drift is `0.000000` while the separately retained radius scales by exactly `2.750000×`. Under non-orthogonal block-$\mathrm{GL}_d$ shear (anisotropic scales `[0.25..4.0]`), **naive unit-sphere projection fails invariance** (`drift = 0.0803 rad` on Suite 1, `0.4024 rad` on Suite 2), whereas **metric-transported covariant dual-sphere** (`drift = 2.00e-15` / `1.11e-15`) and **Arm C energy** (`E_sym drift = 2.08e-17`, `E_compat drift = 2.86e-14`) achieve exact $\mathrm{GL}_d$ invariance.
2. **Explicit Falsification of Naive Geometric / Energy Presumptions (Negative Controls Verified):**
   - **False-Consistency Theorem (`WRONG_ATTRACTOR_CONTRACTING`):** Both consistent Stagecraft assignments (`SAT: (1,1,1,0,0)` and `UNSAT: (1,0,0,1,0)`) satisfy $E_{\text{sym}} = 0$. In Suite 1, `WRONG_ATTRACTOR_CONTRACTING` exhibits **extreme angular contraction** ($\rho_\theta = 0.0009 \ll 0.6$) AND **strict monotonic energy descent** ($\Delta E_{\text{sym}} = -0.2671$, terminal $E_{\text{sym}} = 0.0110$) at **`0.0%` behavioral accuracy** — and **fools Arm C and Arm D transition classifiers (`0.0%` exact accuracy on that regime)**. Neither angular contraction nor energy descent implies correct reasoning.
   - **Non-Contracting Valid Revision (`DARK_REVISION_NONCONTRACTING`):** Achieves **`100.0%` behavioral accuracy** despite strong angular expansion ($\rho_\theta = 10.4459 \gg 1.2$), falsifying any claim that non-contraction implies error. Furthermore, Arm D's trajectory-Mahalanobis component penalized this valid dark revision (`mean_selective_score = -3.8987`) *more harshly* than `WRONG_ATTRACTOR_CONTRACTING` (`-2.4216`) — an important negative finding exposing the hazard of unconditioned trajectory-anomaly penalties on dark-revising models (`GAUGE-05`: `79%–91%` Schur dark revision).
   - **Polar-Angle Singularity Near Calibration Mean (Why Radius Retention Is Essential):** On Arm B `PRESERVE_VALID`, centered whitened unit vectors sit close to the calibration origin $\mu$ (small Mahalanobis radius $r^{(M)}$), amplifying small noise into spurious angular swings (`transition_exact_acc = 0.0417`). This directly validates retaining radius $r$ as a separate observable alongside $u \in S^{d-1}$.
3. **Honest `HOLD` Behavior on `GAUGE-05` Null-Calibration Stress (`Suite 2`, `n = 36` Roots = `144` Plays):**
   - When terminal full-vocabulary confidence dominates correctness and detects formatting competitors (mirroring `GAUGE-05`'s real Nanbeige empirical finding), **Arm A wins decisively** (`SelAUROC = 0.9823`, `CondRisk@60 = 4.7%`, `Brier = 0.1619`).
   - All three intrinsic/combined arms **degrade** both selective risk (`-12.8 pp` to `-33.7 pp` worse than Arm A) and Brier calibration (`-0.0115` to `-0.0287` worse than Arm A; 95% CIs strictly negative), with Arms B and C scoring *below* their own shuffled-visit controls (`0.517 vs 0.574`; `0.496 vs 0.576`). Every arm returns MAM-01 **`HOLD`**.

---

## 3. Three-Dimension Tournament Results (CPU Fixtures — Uncollapsed Reporting)

### 3.1 Suite 1 — Controlled Mechanistic Stagecraft Regimes (`n_cal = 24`, `n_dev = 42` Roots = `168` Plays = `336` Probes)

All four arms share identical frozen behavioral `BLC-21` Quad scores (`QuadAUROC = 0.7287`, `PosR = 0.7024`, `NegSp = 0.8611`, `BinInv = 0.7381`, `BinJoint = 0.4286`, `AntiGoodhart = True`, $\Delta p_{\text{flip}} = +0.1940$ `[+0.013, +0.365]`, $|\Delta p_{\text{rew}}| = 0.2148$ `[0.113, 0.326]`, $M_{\text{SNR}} = -0.0208$ `[-0.239, +0.210]`).

| Arm | Dim 1: Trans Macro-F1 / OOD `UNKNOWN` Rec | Dim 1: Sel AUROC (`Shuf`) | Dim 1: Uncond FA@60% (`k/168`) | Dim 1: Cond Risk@60% (`k/101`, CP95) / $\Delta$ vs A / $\Delta$ vs Shuf | Dim 2: Brier (`orig -> rew`, $\Delta_{\text{rew}}$) / 10-bin ECE | Dim 2: Paired Root $\Delta$Brier vs A [95% CI] / vs Shuf [95% CI] | Dim 3: Analyt. FLOPs Ovhd / CPU Fixture `ms/quad` | Suite 1 Fixture Gate |
|---|---|---:|---:|---|---|---|---|---|
| **Arm A** *(Native 2-Pass)* | `0.392` / `0.000` | `0.107` (`0.107`) | `65/168` (`38.7%`) | `65/101 = 64.4%` `[54.2%, 73.6%]` / `—` / `+0.0 pp` | `0.3215` (`0.2757 -> 0.3674`, `+0.0917`) / `0.2179` | `—` / `—` | `0.000002%` / `2.09 ms` | `HOLD` |
| **Arm B** *(Spherical + Radius)* | `0.388` / **`1.000`** | `0.761` (`0.615`) | `24/168` (`14.3%`) | `24/101 = 23.8%` `[15.9%, 33.3%]` / `+40.6 pp` / `+4.0 pp` | `0.2263` (`0.2211 -> 0.2315`, `+0.0104`) / **`0.0593`** | `+0.0952` `[+0.053, +0.140]` / `+0.0201` `[+0.0002, +0.039]` | `0.000018%` / `62.17 ms` | `APPARATUS_SIGNAL` *(fixture only)* |
| **Arm C** *(Constraint Energy)* | **`0.609`** / **`1.000`** | **`1.000`** (`0.907`) | `5/168` (`3.0%`) | `5/101 = 5.0%` `[1.6%, 11.2%]` / `+59.4 pp` / `+15.8 pp` | **`0.2217`** (`0.2160 -> 0.2273`, `+0.0113`) / `0.1277` | `+0.0998` `[+0.058, +0.143]` / `+0.0094` `[-0.003, +0.022]` | `0.000005%` / `14.65 ms` | `APPARATUS_SIGNAL` *(fixture only)* |
| **Arm D** *(Combined Meta-Coda)* | **`0.609`** / **`1.000`** | `0.917` (`0.550`) | `24/168` (`14.3%`) | `24/101 = 23.8%` `[15.9%, 33.3%]` / `+40.6 pp` / `+6.9 pp` | `0.2224` (`0.2169 -> 0.2279`, `+0.0110`) / `0.1090` | `+0.0991` `[+0.057, +0.143]` / **`+0.0268`** `[+0.006, +0.047]` | `0.000025%` / `90.16 ms` | `APPARATUS_SIGNAL` *(fixture only)* |

*Note on Suite 1 interpretation:* Suite 1 intentionally embeds structured OOD, rewrite-fragile, and contradictory-predicate failure regimes to verify that each observer instrument detects its target failure mode AND loses signal under visit shuffling (`Arm D SelAUROC: 0.917 -> 0.550`; `Arm B: 0.761 -> 0.615`). It does **not** prove real-checkpoint lift on `Nanbeige 4.3-3B`.

### 3.2 Suite 2 — `GAUGE-05` Null-Calibration Stress Control (`n_cal = 24`, `n_dev = 36` Roots = `144` Plays)

Shared behavioral `BLC-21` Quad metrics: `QuadAUROC = 0.9487`, `PosR = 0.6389`, `NegSp = 0.8704`, `BinInv = 0.2500`, `BinJoint = 0.0833`, $\Delta p_{\text{flip}} = +0.2990$, $|\Delta p_{\text{rew}}| = 0.2917$, $M_{\text{SNR}} = +0.0074$ `[-0.094, +0.117]`.

| Arm | Trans Macro-F1 | Sel AUROC (`Shuf`) | Uncond FA@60% (`k/144`) | Cond Risk@60% (`k/86`, CP95) / $\Delta$ vs A | Brier (`orig -> rew`) / 10-bin ECE | Paired Root $\Delta$Brier vs A [95% CI] | Suite 2 MAM-01 Gate |
|---|---:|---:|---:|---|---|---:|---|
| **Arm A** *(Native 2-Pass — WINNER)* | `0.405` | **`0.982`** (`0.982`) | **`4/144` (`2.8%`)** | **`4/86 = 4.7%`** `[1.3%, 11.5%]` / `—` | **`0.1619`** (`0.1602 -> 0.1637`) / `0.2627` | `—` | `HOLD` *(baseline)* |
| **Arm B** *(Spherical + Radius)* | `0.250` | `0.517` (`0.574`) | `33/144` (`22.9%`) | `33/86 = 38.4%` `[28.1%, 49.5%]` / **`-33.7 pp`** | `0.1734` (`0.1720 -> 0.1748`) / `0.2621` | `-0.0115` `[-0.013, -0.010]` | **`HOLD`** |
| **Arm C** *(Constraint Energy)* | `0.459` | `0.496` (`0.576`) | `30/144` (`20.8%`) | `30/86 = 34.9%` `[24.9%, 45.9%]` / **`-30.2 pp`** | `0.1907` (`0.1891 -> 0.1922`) / `0.2879` | `-0.0287` `[-0.035, -0.023]` | **`HOLD`** |
| **Arm D** *(Combined Meta-Coda)* | `0.459` | `0.841` (`0.817`) | `15/144` (`10.4%`) | `15/86 = 17.4%` `[10.1%, 27.1%]` / **`-12.8 pp`** | `0.1826` (`0.1811 -> 0.1840`) / `0.2766` | `-0.0206` `[-0.025, -0.017]` | **`HOLD`** |

---

## 4. Deliverables Index & Reproducibility

- **Pinned Provenance & Config Matrix:** [`configs/upstream_pins.json`](configs/upstream_pins.json), [`configs/tournament_matrix.json`](configs/tournament_matrix.json), [`configs/arm_a_native_two_pass.json`](configs/arm_a_native_two_pass.json), [`configs/arm_b_spherical_observer.json`](configs/arm_b_spherical_observer.json), [`configs/arm_c_energy_observer.json`](configs/arm_c_energy_observer.json), [`configs/arm_d_combined_meta_coda.json`](configs/arm_d_combined_meta_coda.json)
- **LSA Notation & Proofs:** [`LSA_SPEC.md`](LSA_SPEC.md), [`src/lsa_notation.py`](src/lsa_notation.py), [`receipts/lsa_audit.json`](receipts/lsa_audit.json)
- **Parameter & Footprint Estimates:** [`FOOTPRINT_ESTIMATES.md`](FOOTPRINT_ESTIMATES.md), [`src/footprint_estimator.py`](src/footprint_estimator.py), [`receipts/footprint_audit.json`](receipts/footprint_audit.json)
- **Prospective Nested-Loop Architectures (Review Only):** [`ARCHITECTURE_PROPOSALS.md`](ARCHITECTURE_PROPOSALS.md), [`configs/prospective_nested_loops.json`](configs/prospective_nested_loops.json)
- **VRAMorama GPU & AMD XDNA2 NPU Compatibility Manifests:** [`manifests/HARDWARE_COMPATIBILITY.md`](manifests/HARDWARE_COMPATIBILITY.md), [`manifests/vramorama_gpu_manifest.json`](manifests/vramorama_gpu_manifest.json), [`manifests/npu_deli_manifest.json`](manifests/npu_deli_manifest.json)
- **Replayable Receipts & Integrity Checksums:** [`receipts/tournament_summary.json`](receipts/tournament_summary.json), [`receipts/suite1_mechanism_tournament.json`](receipts/suite1_mechanism_tournament.json), [`receipts/suite2_gauge05_null_stress.json`](receipts/suite2_gauge05_null_stress.json), [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)
- **Tests:** [`tests/test_nb_sphere_energy_01.py`](tests/test_nb_sphere_energy_01.py)

### Next Unresolved Decision (Requires Explicit Human Authorization)
Whether to authorize **Stage B (Frozen-Only Live Checkpoint Run)** on real `Nanbeige/Nanbeige4.3-3B@1839e48b` (converting `nanbeige4.3` to `xdna2_deli_q4_1_v1` for `0 MiB` VRAM XDNA2 NPU + BF16 exact-parity verification on fresh Stagecraft development quads, running EvalMath strict preflight before touching any sealed split or authorizing any prospective training proposal `P1–P4`).
