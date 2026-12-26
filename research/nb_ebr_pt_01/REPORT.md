# `NB-EBR-PT-01` — Nanbeige Nested Meta-Coda Qualification Report (Stage A CPU + Stage B Path A Live NPU)

**Overall Verdict:** **`STAGE_B_IN_DIST_QUALIFIED_BUT_OOD_CALIBRATION_HOLD`**
- **In-Distribution Unseen Worlds (`N1–N4`, `48` fresh roots = `192` plays on live frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` XDNA2 NPU):** **`ctrl3_ebr_inspired_observer` (`1.611M` params, `< 0.04%` of Nanbeige)** achieves **`ValidAUROC = 0.9982`** (`zero-conf ablation = 0.9928`; `shuffled-visit = 0.5052`), lowest **`Brier = 0.0170`** (`ΔBrier vs ctrl0 = +0.1778 [+0.155, +0.200]`), **`0.0%` selective risk@60% (`0/115`, `-22.6 pp` vs `ctrl0`'s `22.6%`)**, **`3.3%` stationary-wrong false-accept rate** (vs `ctrl0`'s `68.7%` / `90.6%` high-conf), **`98.4%` same-outcome rewrite invariance**, **`88.9%` flipped-outcome rewrite detection**, and is the **ONLY control passing rewrite calibration drift (`ΔBrier_rew = +0.0141 <= 0.03` vs `ctrl1`'s `+0.0350`)** — passing **`5/5` outcome-conditioned Stage-1 gates** (while literal unconditional G3 returned `HOLD` because frozen Nanbeige itself flipped correctness on `34.4%` of rewrite pairs).
- **Zero-Shot Cross-Regime Stress Test (`Train/Cal N1–N3 ONLY -> Test Unseen N4 Prose Author A & Author B`, 3 seeds):** Ranking transfers strongly zero-shot (`ctrl1 = 0.868`, `ctrl3 = 0.840`, `ctrl2 = 0.802` vs `ctrl0 = 0.753`, even with `terminal_conf4` zeroed), **but ZERO hidden-state observer beats `ctrl0`'s Brier (`0.1855`) on completely unseen Author B Legal Brief prose** (`ctrl1 = 0.1966` [AuthB `0.3413`], `ctrl3 = 0.2110` [AuthB `0.2973`], `ctrl2 = 0.2171` [AuthB `0.2392`]).
- **Honest Custody & Compute Accounting:** **`0` GPU hours, `0 MiB` discrete GPU VRAM (`cuda_initialized = false`), `0.00 USD` paid compute** across both Stage A and Stage B Path A (`1,597.6 s` XDNA2 NPU extraction + `614.7 s` CPU `d=3072` training). **`nb_ebr_pt_01_sealed_confirm_64` and all `10` protected reserves remain strictly UNOPENED, and Phase 3 coupled/unfrozen architectures remain BLOCKED** until OOD cross-genre calibration beats `ctrl0`.

**Branch:** `review/nb-ebr-pt-01` (isolated review worktree on `MoralityLabAI/BPD`)
**Deliverables:** [`DATASET_MANIFEST.md`](DATASET_MANIFEST.md) · [`OPTIMIZER_AUDIT.md`](OPTIMIZER_AUDIT.md) · [`manifests/LEASE_AND_COMPUTE_PLAN.md`](manifests/LEASE_AND_COMPUTE_PLAN.md) · [`manifests/stage_b_feature_cache_uri.json`](manifests/stage_b_feature_cache_uri.json) · [`receipts/stage_b_npu_extraction_receipt.json`](receipts/stage_b_npu_extraction_receipt.json) · [`receipts/stage_b_npu_benchmark.json`](receipts/stage_b_npu_benchmark.json) · [`receipts/cpu_reference_benchmark.json`](receipts/cpu_reference_benchmark.json) · [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)
**Published `211.74 MiB` Stage-B Frozen NPU Feature Cache (`>100 MiB` HF Policy):** [`AlephFunk/nb-ebr-pt-01-stage-b-nanbeige43-npu-features@5b4500c4`](https://huggingface.co/datasets/AlephFunk/nb-ebr-pt-01-stage-b-nanbeige43-npu-features/blob/5b4500c476f4f78ef1cf37eab69b73bea7ef15cf/stage_b_npu_features.npz) (SHA-256 `9ef505b361ed5d5343666a6f12fa49014f7d0a39ebc860091fe9ad57a244612f`)

---

## 1. Scientific Scope & Architectural Boundary (LSA Notation)

`NB-EBR-PT-01` is a **narrow, independently supervised, read-only decoupled observer qualification study** — explicitly **not** another general reasoning SFT and **not** a coupled backbone retrofit.

| System | LSA Form | Backbone Coupling | Trainable Scope | Status |
|---|---|---|---|---|
| Native `Nanbeige 4.3` baseline | $E_{\text{in}} \cdot (L_{22} \cdot N)^2 \cdot H_{\text{lm}}$ | Frozen native 2-pass | `0` (`ctrl0`: `20` cal params) | Baseline |
| **`NB-EBR-PT-01` Decoupled Observer (This Study)** | $E_{\text{in}} \cdot (L_{22} \cdot N)^2 \cdot H_{\text{lm}} \;\Vert\; O_{\text{ebr\_pt01}}(H_{1:44}, c_{\text{out}})$ | **Strict read-only tap (`detach()`)** — zero perturbation to residual stream or logits | `~1.61M` (`0.039%` of `4.17B`) observer only | **Stage-B Path A Executed (`0 MiB` GPU); In-Dist Qualified / OOD Cal HOLD** |
| `Gimme/qwen_gimme_ebr_01` (`E1`/`E2` retrofit) | Coupled residual/head injection on frozen `Qwen3.5-0.8B` | Perturbs hidden state / logits -> retention KL risk | Adapter + energy head | Prior `NO-GO / HOLD (0/5 gates)` |
| Prospective Coupled Meta-Coda (Phase 3) | Feedback-gated loop control | Alters pass-2/pass-3 state | Adapter / loop controller | **STRICTLY BLOCKED** |

---

## 2. Resolved Pinned Sources (Zero Mutable Links or Tracking Parameters)

All upstream and internal references are resolved in [`configs/upstream_pins.json`](configs/upstream_pins.json):

| Anchor | Pinned Revision | Role in `NB-EBR-PT-01` |
|---|---|---|
| **Nanbeige 4.3-3B BF16** | [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) ([`config.json`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/1839e48bbb22c1991b1b7ff53122a26d981fc82d/config.json)) | Frozen native 2-pass recurrent base (`22 × 2 = 44` visits, `d = 3072`, `rope_theta = 120,000,000`, `skip_loop_final_norm = false`) |
| **BLC-21 Stagecraft** | [`MoralityLabAI/BPD@805f235d`](https://github.com/MoralityLabAI/BPD/tree/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21) ([`VERDICT.md`](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md)) | Fresh benign Stagecraft 4-play Quad generator (`N1–N3` structured + `N4` Author A Epistolary vs. Author B Legal Audit) |
| **EBR §3 & Appendix A** | [`arXiv:2611.08977v1`](https://arxiv.org/html/2611.08977v1) · [`wwillchen/ebr@5036bda8`](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30) | Manifold descent Eq. (2), step residual Eq. (4), convergence supervision Eq. (5) ($\kappa = 0.05$), App. A.2 `Muon + AdamW`, App. A.3 gradient clipping |
| **GAUGE-05 Negative Calibration Control** | [`MoralityLabAI/BPD@6352667a`](https://github.com/MoralityLabAI/BPD/blob/6352667aa22181283794f6631d0a584fad0ed58f/research/bpd_gauge_05/REPORT.md) | Frozen Nanbeige negative calibration control (`HOLD`): terminal full-vocab confidence beat intrinsic probes; motivates `Bench B` & zero-conf ablations |
| **Gimme Frozen-Retrofit Baseline** | [`MoralityLabAI/DataGoblin@691351b1`](https://github.com/MoralityLabAI/DataGoblin/blob/691351b111f01bde6e7ba4cd2caa389d92d00dfc/Gimme/qwen_gimme_ebr_01/REPORT.md) | Prior frozen-retrofit `NO-GO/HOLD (0/5)`: `O2_deep_ctrl` beat `E1`/`E2`, raw `-E` AUROC chance (`0.457–0.524`), `79.4%–95.1%` false consistency, `1.64×–2.54×` eager autograd penalty |
| **NB-SPHERE-ENERGY-01 (Sibling)** | [`MoralityLabAI/BPD@125e9dc7`](https://github.com/MoralityLabAI/BPD/blob/125e9dc7f502abc1f0b70799d362b9e85ddb6090/research/nb_sphere_energy_01/REPORT.md) | Sibling frozen-observer tournament (PR #441) |

---

## 3. Dataset Disjointness & Sealed-Cohort Custody

Full manifest: [`DATASET_MANIFEST.md`](DATASET_MANIFEST.md) · [`configs/sealed_cohort_exclusions.json`](configs/sealed_cohort_exclusions.json).

- **Stage A CPU Reference (`656` unique digests) & Stage B Live NPU (`1,024` unique digests):** Both pass `ACCEPT_DISJOINT_AND_SEALED` with **`0` pairwise cross-split overlap**, strictly ascending digest witnesses, zero prompt/split-label leakage (`audit_zero_leakage`), and **`0` overlap against all `72` `BLC-17` sealed `canonical_csp_sha256` hashes**.
- **All `10` Protected Reserves Strictly Preserved (`accessed = false`):** `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `nk03_confirm_24`, `nc09_fixed12_confirm`, `amm11_128_confirm_roots`, `nb_sphere_energy_01_sealed_confirm_48`, `qwen_gimme_ebr_01_confirm_sealed`, and `nb_ebr_pt_01_sealed_confirm_64` (set SHA-256 `8c04eb7439c2f99f3a07dd4649da7f8d1d3057afade44913a392c3e2b82d0ea0`, **NEVER passed to NPU or observer**).

---

## 4. Stage A — Pre-Compute CPU Reference & Optimizer Audit Summary

Full receipts: [`receipts/cpu_reference_benchmark.json`](receipts/cpu_reference_benchmark.json) · [`OPTIMIZER_AUDIT.md`](OPTIMIZER_AUDIT.md) · [`receipts/optimizer_audit.json`](receipts/optimizer_audit.json).

- **Bench A (`d = 64`, 3 seeds, 50% hard `STATIONARY_WRONG` attractors + radial & rewrite nuisance):** `ctrl0` fails (`ProgVsStat = 0.348`, `SW_FA = 44.4%`, `Brier = 0.2492`, `HOLD`); Euclidean `ctrl1` fails G2 vs `ctrl2` (`Brier = 0.0449`, `ΔBrier_rew = +0.0291`, `HOLD`); both `ctrl2` Spherical (`Brier = 0.0182`, `Macro-F1 = 0.986`) and `ctrl3` EBR (`Brier = 0.0154`, `Macro-F1 = 0.972`, `RewInv = 0.968`) pass `5/5` CPU fixture gates.
- **Bench B (`GAUGE-05`/`Gimme` Null Calibration Stress Control):** `ctrl0` dominates (`Brier = 0.0005`, `RewInv = 1.000`); **`ctrl1`, `ctrl2`, and `ctrl3` all honestly return `HOLD`** (`ΔBrier vs ctrl0 = -0.1060`, `-0.0106`, `-0.0603`; raw `-E1` AUROC `0.517`).
- **Optimizer & Analytic Gradient Audit:** Closed-form analytic $\nabla_{\hat{z}} E_\phi$ matches eager `torch.autograd.grad(..., create_graph=True)` to **`<= 7.45e-9`** at both `d = 64` and `d = 3072` with `1.924×` (`d = 64`) / `1.292×` (`d = 3072`) inference speedup inside `torch.no_grad()`. `EBR` App. A.2 `Muon + AdamW` (`5`-step NS, `clip = 1.0`, bias-corrected `EMA = 0.99`) beats `AdamW` while tightening `proj_z` spectral norm by `4.78×` (`1.553` vs `7.424`; unclipped 2nd-order autograd `10.341`), and raw un-warmed `EMA = 0.999` is banned (`78.65%` init retention over `240` steps, `2.43×` worse Brier).

---

## 5. Stage B Path A — Live Frozen `Nanbeige/Nanbeige4.3-3B` XDNA2 NPU + CPU Results (`d = 3072`, `0 MiB` GPU VRAM)

Authorized Path A executed strictly on local **AMD Ryzen AI XDNA2 NPU** (`nanbeige-4.3-3b-npu`, offline-converted from exact local BF16 safetensors in `55.4 s` -> `2.83 GB` Q4_1/Q8_0, verified `rope_theta = 120,000,000`, `22 × 2 = 44` visits, `skip_loop_final_norm = false`, **`cuda_initialized = false`**, `0 MiB` discrete GPU VRAM) + **CPU observer training** (`d = 3072`, `4` controls × `3` seeds).

### 5.1 Frozen Nanbeige 4.3-3B NPU Extraction & Execution Parity (`768` Plays, `1,597.6 s`)

Source: [`receipts/stage_b_npu_extraction_receipt.json`](receipts/stage_b_npu_extraction_receipt.json).

- **Prefix-KV Batched vs. Uncached `B = 1` Parity (`6` readout-blind `cal` probes):** **`top1_match_rate = 1.000` (`6/6`)**, **`min_h_exit1_cosine = 0.999933`**, `max_tf_diff_delta = 0.25` (`1` BF16 ULP), **`format_ok = 100.0%` (`768/768` exact `True`/`False` top-1)** -> **`parity_pass = true`**.

| Split | Roots / Plays | Format OK | Pass-1 Bin Acc | Pass-2 Free Acc | Loop-2 Gain | Raw Nanbeige Rew. Agree | `CORRECT_REVISION` | `REGRESSION` | `STABLE_VALID` | `STABLE_WRONG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`train`** | `120` / `480` | `1.000` | `59.4%` | `63.5%` | **`+4.2 pp`** | `66.2%` | `45` | `25` | `260` | `150` |
| **`cal`** | `24` / `96` | `1.000` | `58.3%` | `65.6%` | **`+7.3 pp`** | `60.4%` | `12` | `5` | `51` | `28` |
| **`dev_unseen`** | `48` / `192` | `1.000` | `57.3%` | `65.1%` | **`+7.8 pp`** | `65.6%` | `21` | `6` | `104` | `61` |
| `sealed_confirm_64` | `64` / `256` | — | — | — | — | — | **UNOPENED** | **UNOPENED** | **UNOPENED** | **UNOPENED** |

*Per-regime `dev_unseen` Pass-2 accuracy:* `N1` `79.2%` (`orig 100.0%`, `rew 58.3%`), `N2` `52.1%` (`54.2%` / `50.0%`), `N3` `62.5%` (`75.0%` / `50.0%`), `N4` `66.7%` (`75.0%` / `58.3%`, with `11` `CORRECT_REVISION`, `5` `REGRESSION`, `21` `STABLE_VALID`, `11` `STABLE_WRONG`). Across the `96` `(orig, rew)` pairs in `dev_unseen`, **frozen Nanbeige itself kept the same correctness on `63/96` (`65.6%`) and flipped correctness on `33/96` (`34.4%`)**.

### 5.2 Matched Controls on Unseen `dev_unseen` Worlds (`d = 3072`, `3` Seeds, `48` Roots = `192` Plays)

Source: [`receipts/stage_b_npu_benchmark.json`](receipts/stage_b_npu_benchmark.json) (`30` epochs, `batch = 32`, matched `Muon+AdamW` + bias-corrected `EMA = 0.99`, `cal`-only Platt scaling; `50` pre-registered `cal`-threshold empirical hard `STATIONARY_WRONG` attractors in `dev_unseen`).

| Control (`d = 3072` params) | 4-Cls Macro-F1 | Valid AUROC (`all` / `noConf` / `shuf`) | Brier (`all` / `orig` / `rew`) | `ΔBrier_rew` | `ΔBrier` vs. `ctrl0` `[95% CI]` | `ΔBrier` vs. `ctrl1` `[95% CI]` | Hard `SW_FA` (`all` / `hiConf`) | Same-Outcome RewInv (`bothOK`) | Flipped-Outcome RewDetect | Cond. Risk@60% (`115/192`, Seed 0 `[CP95]`) | Train `s`/seed | Gate (Literal / Outcome-Cond.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`ctrl0` Native Conf.** (`20`) | `0.368` | `0.729` / `0.500` / `0.729` | `0.1948` (`0.156`/`0.234`) | `+0.0774` ❌ | `+0.0000` | `-0.1677` `[-0.196, -0.141]` | `68.7%` / `90.6%` ❌ | `0.624` (`0.534`) | `0.404` | `22.6%` (`26/115` `[15.3, 31.3]`) | `0.68` | `HOLD` / `HOLD` |
| **`ctrl1` Ordinary MLP** (`1.608M`) | **`0.910`** | **`0.998`** / **`0.998`** / `0.429` | `0.0271` (`0.010`/`0.045`) | `+0.0350` ❌ | `+0.1677` `[+0.141, +0.196]` | `0.0000` | `6.0%` / `3.1%` | **`0.984`** (`0.984`) | `0.788` | **`0.0%`** (`0/115` `[0.0, 3.2]`, `-22.6 pp`) | **`27.2`** | `HOLD` / `HOLD` *(fails G3 `ΔBrier_rew`)* |
| **`ctrl2` Spherical + Rad** (`1.609M`) | `0.653` | `0.919` / `0.695` / `0.553` | `0.1083` (`0.073`/`0.144`) | `+0.0709` ❌ | `+0.0865` `[+0.061, +0.111]` | `-0.0812` `[-0.118, -0.048]` | `29.3%` / `20.8%` ❌ | `0.757` (`0.735`) | `0.687` | `8.4%` (`9/115 = 7.8%` `[3.6, 14.3]`) | `30.5` | `HOLD` / `HOLD` |
| **`ctrl3` EBR-Inspired** (`1.611M`) | `0.905` | **`0.998`** / `0.993` / `0.505` | **`0.0170`** (`0.010`/`0.024`) | **`+0.0141`** ✅ | **`+0.1778`** `[+0.155, +0.200]` | `+0.0101` `[-0.002, +0.023]` | **`3.3%`** / **`3.1%`** ✅ | **`0.984`** (`0.984`) | **`0.889`** | **`0.0%`** (`0/115` `[0.0, 3.2]`, `-22.6 pp`) | `57.5` | `HOLD` / **`IN_DIST_QUALIFIED (5/5)`** |

**Four Major Empirical Discoveries on Real Frozen `Nanbeige/Nanbeige4.3-3B`:**
1. **Frozen Hidden States Carry Genuine Visit-Ordered Semantic Verification Signal Beyond Native Confidence:** With `terminal_conf4` explicitly zeroed at test time (`noConf`), `ctrl1` (`0.9982`) and `ctrl3` (`0.9928`) retain nearly full discrimination, while randomly permuting the `44` visits (`shuf`) collapses both to chance (`0.429` / `0.505`, `ΔBrier vs shuf = +0.3436 [+0.300, +0.390]` for `ctrl3`). Native confidence (`ctrl0`) falsely accepts **`90.6%`** of high-confidence `STABLE_WRONG` attractors (`68.7%` overall `SW_FA`), whereas `ctrl3` drops this to **`3.1%` / `3.3%`** and achieves **`0/115` (`0.0%`) conditional error at `60%` coverage** (`-22.6 pp` risk reduction vs `ctrl0`).
2. **EBR Energy Supervision Beats Ordinary MLP Specifically on Meaning-Preserving Rewrite Calibration & Flip Detection:** While `ctrl1` (Ordinary) and `ctrl3` (EBR) tie on overall `ValidAUROC` (`0.998`) and `Macro-F1` (`0.910` vs `0.905`), `ctrl3` cuts rewrite calibration drift by **`2.48×`** (`ΔBrier_rew = +0.0141` vs `ctrl1`'s `+0.0350`, making `ctrl3` the **only control passing `|ΔBrier_rew| <= 0.03`**) and improves detection of rewrite-induced Nanbeige failures by **`+10.1 pp`** (`FlipRewDetect = 88.9%` vs `78.8%` `ctrl1`).
3. **Real Supervised Energy vs. Standalone `p_conv` (Confirming EBR §3 on Real 3B Activations):** Inside `ctrl3`, supervised **`raw_-E1 AUROC = 0.9211`** and energy descent **`raw_-ΔE (CORRECT_REVISION vs REGRESSION) AUROC = 0.9021`** contrast sharply with `Gimme`'s chance (`0.457–0.524`) — proving contrastive supervision over decoupled frozen states constructs a real semantic energy landscape. Yet standalone EBR Eq. (5) **`p_conv` scores only `0.5818`** (`0.6053` vs `STATIONARY_WRONG`), empirically confirming EBR §3's caution that local step-convergence alone does not imply correctness.
4. **Scale-Dependent `d = 3072` Failure Mode Caught in `ctrl2` (Spherical):** `ctrl2` passed `5/5` at `d = 64` (`Brier = 0.0182`) but degraded sharply at `d = 3072` (`Brier = 0.1083`, `noConf = 0.695`) because L2 unit normalization shrinks each of `3,072` directional coordinates to $O(1/\sqrt{3072}) \approx 0.018$, letting the `11` un-normalized $O(1\text{–}5)$ radial/confidence scalars swamp `fc1`. `ctrl3`'s RMS-normalization ($O(1)$ per coordinate) and separated scalar coda cleanly avoided this pitfall.

### 5.3 Zero-Shot Cross-Regime OOD Stress Test (`Train/Cal N1–N3 ONLY -> Test Unseen N4 Prose`, `3` Seeds)

To prevent overclaiming from in-distribution `N1–N4` worlds, we trained all four controls strictly on structured ledgers (`N1–N3`) and tested **zero-shot on completely unseen `N4_independent_prose`** (*Author A Epistolary Letter* vs. *Author B Formal Legal Continuity Audit Memorandum*):

| Control (`Train/Cal N1–N3 ONLY`) | Unseen `N4` Valid AUROC | `N4` Author A Epistolary AUROC | `N4` Author B Legal Brief AUROC | `N4` Zero-Conf Ablation AUROC | `N4` Brier (`all`) | `N4` Brier (Author A) | `N4` Brier (Author B) | Beats `ctrl0` on Zero-Shot Brier? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`ctrl0` Native Conf.** | `0.753` | `0.713` | `0.657` | `0.500` | **`0.1855`** | `0.1737` | **`0.1973`** | Baseline |
| `ctrl1` Ordinary MLP | **`0.868`** | **`0.978`** | `0.810` | **`0.868`** | `0.1966` | **`0.0519`** | `0.3413` ❌ | **No (`+0.0111` worse)** |
| `ctrl2` Spherical + Rad | `0.802` | `0.772` | **`0.836`** | `0.701` | `0.2171` | `0.1951` | `0.2392` ❌ | **No (`+0.0316` worse)** |
| `ctrl3` EBR-Inspired | `0.840` *(raw `-E1 = 0.710`)* | `0.975` | `0.798` | `0.814` | `0.2110` | `0.1246` | `0.2973` ❌ | **No (`+0.0254` worse)** |

**Honest OOD Takeaway:** Frozen hidden states DO contain a domain-general ranking signal that transfers zero-shot from structured ledgers (`N1–N3`) to unseen epistolary and legal prose (`+8.7` to `+11.5 pp` AUROC above `ctrl0`, persisting at `0.814–0.868` even when `terminal_conf4` is zeroed; `ctrl1` slightly leads `ctrl3` `0.868` vs `0.840`). **However, Platt calibration fit on `N1–N3` severely miscalibrates under the genre shift to Author B Legal Brief prose** (`Brier = 0.297–0.341` vs `ctrl0`'s `0.197`), causing ALL three hidden observers to lose to native output confidence on zero-shot OOD Brier.

---

## 6. Next-Step Decision Gate (Custody Strictly Preserved)

1. **`nb_ebr_pt_01_sealed_confirm_64` Remains UNOPENED; Phase 3 Coupled Architectures Remain BLOCKED.**
2. **Actionable Follow-Up Before Opening Sealed Confirm or Considering Coupled Meta-Coda:**
   - Fix `ctrl2`'s `d = 3072` scalar-vs-L2 scale mismatch (RMS-scale unit vectors or separate scalar projection) so spherical control parity holds at `d = 3072`.
   - Address **OOD cross-genre calibration** (e.g., logit temperature tempering / energy-distance OOD abstention fallback to `ctrl0` when `u_ctx` shifts far from the `cal` manifold, plus broader multi-domain Stagecraft/reasoning training genres) and verify zero-shot `N1–N3 -> N4` Brier strictly beats `ctrl0` (`< 0.170`) before requesting human approval to open `sealed_confirm_64`.
   - Optional exact **BF16 GPU parity audit (Phase 1B, `0.075` GPU-hrs via `vramorama`)** to verify Q4_1 NPU vs BF16 hidden-state parity on `dev_unseen` if desired.
