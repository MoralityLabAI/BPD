# `NB-EBR-GRAFT-01` — Coupled Inter-Pass EBR Re-Architecture on Frozen `Nanbeige/Nanbeige4.3-3B`

**Overall Verdict:** **`INTERPASS_GRAFT_GO_LOCAL_BF16 / EBR_VS_MLP_PARETO_TRADEOFF`**
- **Coupled Inter-Pass Grafting on Frozen `Nanbeige/Nanbeige4.3-3B` (`4.17B` params, unquantized BF16, `\$0.00` cloud spend):** Training only **`2.51M` parameters (`0.060%` of `4.17B`)** strictly at the native Loop-0 → Loop-1 boundary (`h_1 -> h_1'`, zero-init gate, `< 5%` residual shift, `8.4–8.7 GiB` peak reserved VRAM on a local RTX 5080) lifts unseen `dev_unseen` Stagecraft accuracy from **`72.40%` → `100.00%`** (`192/192`, `96/96` rewrite pairs both correct, `+27.60 pp`), lifts zero-shot unseen `N4` Author B Legal Audit Memorandum accuracy from **`70.83%` → `95.83%`** (`+25.00 pp`, overall unseen `N4` `85.42%` → `97.92%`, calibrated OOD Brier **`0.1604` → `0.0168`**, `9.5×` lower), and preserves **`90.0%` (`36/40`, `0.0 pp` forgetting)** on the 40-item unseen multi-token `use_cache=True` general retention canary.
- **Candid Head-to-Head (`arm1` Ordinary MLP vs. `arm2b` Riemannian EBR LM-Only vs. `arm2` Riemannian EBR + Aux Losses, matched to `0.068%` params):**
  - **Accuracy & Zero-Shot OOD Transfer Winner:** `arm1_ordinary_interpass_mlp` (`100.00%` in-dist `nll=0.0030`; **`97.92%` zero-shot OOD `N4`**, `cal_brier=0.0168`).
  - **General-Capability Retention (Lowest KL Drift) Winner:** `arm2b_ebr_lm_only` (`100.00%` in-dist `nll=0.0184`; `95.83%` zero-shot OOD `N4`) cuts retention canary KL drift by **`28.5%–32.2%`** relative to `arm1` (`0.0212` vs `0.0312` in-dist; `0.0129` vs `0.0180` OOD) while keeping `90.0%` (`36/40`) exact canary accuracy.
  - **Auxiliary EBR Loss Competition (`arm2` vs `arm2b`):** Adding `0.70` total weight of online convergence/energy/verif losses (`arm2`) degraded zero-shot OOD accuracy by **`-6.25 pp`** (`89.58%` vs `95.83%`) and inverted `raw_-E` on rare errors (`AUROC = 0.02–0.10`), even though its step-residual `p_conv` achieved strong error detection (`AUROC = 0.9895` in-dist, `0.8093` OOD).
- **Scale-Invariance Bug Caught & Fixed (`v1` Euclidean vs. `v2` Riemannian):** Unscaled Euclidean $\nabla_{\text{Eucl}} E_\phi$ shrank by $O(1/d_{\text{model}})$ at `d = 3072`, starving `v1` EBR to `theta_graft = 0.0022 rad` / `rel_dh = 0.00008` (`72.40%`). Applying the exact unit-RMS-sphere Riemannian Riesz metric factor $\nabla_{\text{Riem}} E_\phi = d_{\text{model}} \cdot \nabla_{\text{Eucl}} E_\phi$ restored dimension-invariant `0.42–0.73 rad` descent and unlocked `99.48%–100.00%` performance.
- **Custody & Compute Accounting:** **`\$0.00` paid cloud compute** (100% local RTX 5080 via `vramorama`, `0 MiB` host-RAM spill). **`nb_ebr_pt_01_sealed_confirm_64` (`sha256: 8c04eb74...`) and all `72` `BLC-17` sealed hashes remain strictly UNOPENED (`accessed = false`, `overlap = 0`).**

**Branch:** `research/nb-ebr-graft-01` (`MoralityLabAI/BPD`)
**Deliverables:** [`README.md`](README.md) · [`configs/graft_matrix.json`](configs/graft_matrix.json) · [`src/nanbeige43_ebr_graft.py`](src/nanbeige43_ebr_graft.py) · [`src/graft_dataset.py`](src/graft_dataset.py) · [`src/probe_5080_vram_parity.py`](src/probe_5080_vram_parity.py) · [`src/train_eval_graft_5080.py`](src/train_eval_graft_5080.py) · [`tests/test_nanbeige43_ebr_graft.py`](tests/test_nanbeige43_ebr_graft.py) · [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)

---

## 1. Architecture & LSA Specification

`Nanbeige/Nanbeige4.3-3B@1839e48b` has a native 2-pass shared 22-layer decoder (`num_hidden_layers = 22`, `num_loops = 2`, `hidden_size = 3072`, `skip_loop_final_norm = false`, `rope_theta = 120,000,000`, untied `vocab = 166,144`, `4.17B` params = `7.77 GiB` BF16), with per-loop KV cache slots `0..21` (Loop 0) and `22..43` (Loop 1).

| Arm | LSA Form | Trainable Params (`%` of `4.17B`) | Objective | Init Parity vs. Base |
|---|---|---:|---|---:|
| **`arm0_frozen_base`** | $E_{\text{in}} \cdot (L_{22} \cdot N) \cdot (L_{22} \cdot N) \cdot H_{\text{lm}}$ | `0` (`0.000%`) | None (frozen BF16) | `0.0` |
| **`arm1_ordinary_interpass_mlp`** | $E_{\text{in}} \cdot (L_{22} \cdot N) \cdot \mathcal{G}_{\text{MLP}}(h_1, h_{\text{mid}}) \cdot (L_{22} \cdot N) \cdot H_{\text{lm}}$ | `2,509,392` (`0.060%`) | Full-vocab Pass-2 LM CE | `0.0` |
| **`arm2b_ebr_lm_only`** | $E_{\text{in}} \cdot (L_{22} \cdot N) \cdot \mathcal{G}_{\text{EBR}}^{(3)}(h_1, h_{\text{mid}}) \cdot (L_{22} \cdot N) \cdot H_{\text{lm}}$ | `2,511,109` (`0.060%`) | Full-vocab Pass-2 LM CE | `0.0` |
| **`arm2_interpass_ebr`** | $E_{\text{in}} \cdot (L_{22} \cdot N) \cdot \mathcal{G}_{\text{EBR}}^{(3)}(h_1, h_{\text{mid}}) \cdot (L_{22} \cdot N) \cdot H_{\text{lm}}$ | `2,511,109` (`0.060%`) | Pass-2 LM CE `+ 0.25` EBR conv `+ 0.20` energy `+ 0.25` verif | `0.0` |

### Exact Riemannian RMS-Sphere Descent (`InterPassEBRModule`)

For every token $t$, let $\hat{z}^{(0)}_t = \operatorname{RMSNorm}(h_{1,t})$, $r_{1,t} = \operatorname{RMS}(h_{1,t})$, and causal Loop-0 mid-layer context $\hat{u}_t = \operatorname{RMSNorm}(h^{(0)}_{\text{layer }10,t})$. On the unit-RMS sphere $(\mathcal{S}_{\text{rms}}, g_{\text{rms}})$ equipped with inner product $g_{\text{rms}}(a, b) = \frac{1}{d} a^\top b$, the exact Riemannian gradient of scalar energy $E_\phi(\hat{z}; \hat{u})$ satisfies:
$$
\mathrm{d}E_\phi(\delta z) = \langle \nabla_{\text{Eucl}} E_\phi, \delta z \rangle_{\text{Eucl}} = g_{\text{rms}}\!\left(d \cdot \nabla_{\text{Eucl}} E_\phi, \delta z\right) \implies \nabla_{\text{Riem}} E_\phi = d \cdot \nabla_{\text{Eucl}} E_\phi.
$$
Each of the $K = 3$ steps evaluates exact closed-form analytic $\nabla_{\text{Eucl}} E_\phi$ (verified `< 1e-12` vs `torch.autograd.grad(..., create_graph=True)`), projects $\nabla_{\text{Riem}} E_\phi$ onto $T_{z^{(k)}} \mathcal{S}_{\text{rms}}$, applies soft-bounded tangent step $\tilde{g}^{(k)} = g_{\mathcal{M}}^{(k)} / \sqrt{1 + \|g_{\mathcal{M}}^{(k)}\|_{\text{rms}}^2}$ (preserving vanishing convergence residual $r_{\text{ebr}}$ near minima while preventing step blowup), retracts onto $\mathcal{S}_{\text{rms}}$, and injects via a per-channel zero-initialized gate:
$$
h_1' = h_1 + \tanh(\gamma_{\text{gate}}) \cdot r_1 \cdot \left(z^{(K)} - z^{(0)}\right), \qquad \gamma_{\text{gate}}^{(0)} = \mathbf{0}.
$$

### Local 16 GiB RTX 5080 Zero-Spill Execution Trick (`probe_5080_*.json`)

Because Loop 0's 22 layers are frozen, Loop 0 executes under `torch.no_grad()` (`0` saved activations), while Loop 1 runs with non-reentrant gradient checkpointing and `logits_to_keep=1`:

| Quantization | Loaded Weights | Peak Alloc / Reserved VRAM | `delta=0` Init Diff | Active-Graft `use_cache=True` Diff | Steady `s/ex` (shared GPU) | Receipt |
|---|---:|---:|---:|---:|---:|---|
| **Unquantized BF16** | `8,020.3 MiB` | **`8,527.6 / 8,662.0 MiB`** (`+507 MiB`) | **`0.0`** | `0.25` (`1` BF16 ULP) | **`0.918 s`** | [`probe_5080_bf16.json`](receipts/probe_5080_bf16.json) |
| **4-bit NF4** | `3,501.7 MiB` | **`4,047.9 / 4,148.0 MiB`** (`+546 MiB`) | **`0.0`** | `0.1875` | `1.065 s` | [`probe_5080_nf4.json`](receipts/probe_5080_nf4.json) |

---

## 2. Stage 1 — In-Distribution Stagecraft (`Train N1–N4` `480` Plays → `dev_unseen` `192` Plays)

Source: [`receipts/receipt_all_regimes_riem_seed42.json`](receipts/receipt_all_regimes_riem_seed42.json) and unscaled `v1` baseline [`receipts/receipt_all_regimes_unscaled_v1_seed42.json`](receipts/receipt_all_regimes_unscaled_v1_seed42.json) (`3` epochs, `grad_accum=8`, `Muon+AdamW` + bias-corrected `EMA`, `cal`-only epoch selection, unquantized BF16, `\$0.00`).

| Arm (`d = 3072`) | `dev_unseen` P2 Acc (`192`) | Loop-2 Gain | `Rew` Both-OK (`96`) | `dev` NLL | `disable_gate` | `shuffle_ctx` | Canary 40 Acc | Canary Mean KL (`max`) | `rel_dh` | `theta_graft` / `ΔE` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`arm0_frozen_base`** (`0`) | `72.40%` | `+22.4 pp` | `50.00%` | `0.7638` | — | — | `90.0%` (`36/40`) | `0.0000` (`0.000`) | `0.0000` | `0.000` / `0.000` | `8,176 MiB` |
| **`arm1_ordinary_interpass_mlp`** (`2.51M`) | **`100.00%`** | **`+50.0 pp`** | **`100.00%`** | **`0.0030`** | `72.40%` | `100.00%` (`nll 0.0095`) | **`90.0%`** (`36/40`) | `0.0312` (`0.688`) | `0.0491` | — | `8,400 MiB` |
| **`arm2b_ebr_lm_only`** *(Riem. `v2`)* (`2.51M`) | **`100.00%`** | **`+50.0 pp`** | **`100.00%`** | `0.0184` | `72.40%` | `97.92%` (`nll 0.0451`) | **`90.0%`** (`36/40`) | **`0.0212`** (`0.437`) | `0.0439` | `0.734 rad` / `-1.651` | `8,724 MiB` |
| **`arm2_interpass_ebr`** *(Riem. `v2`)* (`2.51M`) | `99.48%` | `+49.5 pp` | `98.96%` | `0.0315` | `72.40%` | `97.92%` (`nll 0.0595`) | **`90.0%`** (`36/40`) | `0.0243` (`0.518`) | `0.0324` | `0.535 rad` / `-0.958` | `8,700 MiB` |
| *`arm2_interpass_ebr` (unscaled Eucl. `v1`)* | *`72.40%`* | *`+22.4 pp`* | *`50.00%`* | *`0.7632`* | *`72.40%`* | *`72.40%`* | *`90.0%`* | *`0.0001`* | *`0.00008`* | *`0.0022 rad` / `-0.0025`* | *`8,682 MiB`* |
| *`arm2b_ebr_lm_only` (unscaled Eucl. `v1`)* | *`71.88%`* | *`+21.9 pp`* | *`48.96%`* | *`0.7460`* | *`72.40%`* | *`71.88%`* | *`90.0%`* | *`0.0001`* | *`0.0006`* | *`0.008 rad` / `-0.01`* | *`8,714 MiB`* |

*Note on BF16 GPU vs. Q4_1 NPU Parity:* Frozen unquantized BF16 `Nanbeige4.3-3B` (`arm0`) scores **`72.40%`** on `dev_unseen` (`N1 81.3%`, `N2 60.4%`, `N3 62.5%`, `N4 85.4%`) versus `NB-EBR-PT-01`'s Q4_1 XDNA2 NPU score of `65.1%` (`N4 66.7%`) — quantifying a `+7.3 pp` quantization gap on Stagecraft logic while preserving the exact same `-25` to `-37.5 pp` fragility on inverted rewrites (`N1 100→62.5%`, `N2 79.2→41.7%`, `N3 75.0→50.0%`, `N4 Author A 100→Author B 70.8%`).

---

## 3. Stage 2 — Zero-Shot Cross-Regime OOD Prose Stress Test (`Train/Cal N1–N3 ONLY` → `Test Unseen N4 Prose`)

To test generalization beyond in-distribution saturation — directly targeting the cross-genre bottleneck that held up `NB-EBR-PT-01` — we trained all arms **exclusively on structured ledgers `N1–N3` (`360` plays, `cal = 72`)** and evaluated **zero-shot on unseen `N4_independent_prose` (`48` plays: `24` Author A Epistolary Director Letters + `24` Author B Formal Legal Continuity Audit Memoranda)**.

Source: [`receipts/receipt_ood_n1n3_to_n4_riem_seed42.json`](receipts/receipt_ood_n1n3_to_n4_riem_seed42.json).

| Arm (`Train N1–N3 ONLY`) | Zero-Shot `N4` Acc (`48`) | Author A Epistolary (`24`) | Author B Legal Memo (`24`) | `N4` Rew Both-OK (`24`) | `N4` NLL | `cal`-Platt `N4` Brier (`conf` / `raw_-E`) | `N4` AUROC (`conf` / `p_conv` / `raw_-E`) | Canary 40 Acc | Canary Mean KL (`max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`arm0_frozen_base`** | `85.42%` | `100.00%` | `70.83%` | `70.83%` | `0.5815` | `0.1604` / — | `0.463` / — / — | `90.0%` | `0.0000` (`0.000`) |
| **`arm1_ordinary_interpass_mlp`** | **`97.92%`** (`47/48`) | **`100.00%`** | **`95.83%`** (`+25.0 pp`) | **`95.83%`** | **`0.1727`** | **`0.0168`** / — | **`1.000`** / — / — | **`90.0%`** | `0.0180` (`0.437`) |
| **`arm2b_ebr_lm_only`** *(Riem.)* | `95.83%` (`46/48`) | **`100.00%`** | `91.67%` (`+20.8 pp`) | `91.67%` | `0.2055` | `0.0590` / `0.0400` | `0.957` / `0.696` / `0.261`* | **`90.0%`** | **`0.0129`** (`0.287`) |
| **`arm2_interpass_ebr`** *(Riem.)* | `89.58%` (`43/48`) | **`100.00%`** | `79.17%` (`+8.3 pp`) | `79.17%` | `0.2485` | `0.0597` / `0.0971` | `0.944` / **`0.809`** / `0.102` | `87.5%` (`35/40`) | **`0.0127`** (`0.287`) |

*\*`arm2b_ebr_lm_only` had only 2 errors on `N4` (`n_neg = 2`), so OOD `raw_-E` AUROC has very wide variance; on `cal` (`n = 72`, `N1–N3`), unsupervised emergent `raw_-E` AUROC was `0.773` (`0.884` on `all_regimes cal`).*

---

## 4. Mechanistic & Scientific Findings

1. **Inter-Pass Grafting Solves Zero-Shot Cross-Genre Calibration Where Detached Probing Failed:** In `NB-EBR-PT-01`, all detached observers lost to native confidence on zero-shot `N4` Brier (`0.197–0.217` vs `0.186`) because the frozen model still made `33.3%` errors on `N4` under a shifted hidden distribution. Grafting `2.51M` parameters at Loop 0 → Loop 1 corrects Pass 2's reasoning directly (`Author B Legal Memo`: `70.8% → 95.8%` for `arm1`, `91.7%` for `arm2b`) and cuts `cal`-Platt OOD Brier by **`9.5×`** (`0.1604 → 0.0168`) with **`0.0 pp` forgetting** on 40 unseen multi-token general QA prompts.
2. **Pass 1 (`h_1`) Already Encodes the Problem State; the Graft Unlocks Routing Into Pass 2:** Disabling the inter-pass gate (`disable_gate=True`) instantaneously reverts every trained arm to exact `arm0` (`72.40%` / `85.42%`). Yet swapping `h_mid` across paired worlds (`shuffle_context=True`) leaves `arm1` at `100.0%` (`all_regimes`, `nll 0.0030 → 0.0095`) and `97.92%` (`ood`, `nll 0.1727 → 0.1902`), while degrading `arm2`/`arm2b` modestly (`100.0% → 97.92%`, `nll` roughly doubling). Pass 1's 22-layer exit `h_1` already contains the authority/repeal state; the inter-pass graft learns a `< 5%` geometric realignment that lets Pass 2 attend to inverted rewrites cleanly.
3. **EBR Inductive Bias vs. Ordinary MLP Is a Real Pareto Trade-Off (Honest Negative on Aux Losses):**
   - Pure conservative Riemannian energy descent (`arm2b_ebr_lm_only`, trained with **LM CE only**) matches `arm1` at `100.0%` in-distribution, trails `arm1` by just **1 play (`46/48` vs `47/48`, `-2.08 pp`)** on zero-shot unseen `N4` prose, and achieves **`28.5%–32.2%` lower general-capability KL drift** (`0.0212` vs `0.0312` in-dist; `0.0129` vs `0.0180` OOD; max KL `34–36%` lower).
   - Adding the `0.70`-weight auxiliary convergence/energy/verif losses (`arm2_interpass_ebr`) **hurt** task accuracy (`-6.25 pp` OOD vs `arm2b`, `-8.33 pp` vs `arm1`), dropped 1 logic item on `RETENTION_CANARY_40` (`87.5%`), and caused `raw_-E` sign inversion on rare errors (`AUROC = 0.02–0.10`) once `train_acc > 95%` starved negative energy examples — although its step-residual `p_conv` retained strong error discrimination (`0.9895` in-dist, `0.8093` OOD).
4. **Riemannian Metric Scaling (`d_model`) Is Essential for High-Dimensional EBR Retrofits:** Missing the unit-RMS-sphere Riesz factor $\nabla_{\text{Riem}} E = d \cdot \nabla_{\text{Eucl}} E$ passes micro-scale `d = 64` tests cleanly while silently shrinking `d = 3072` steps by `~3,000×` (`theta = 0.0022 rad`). This mirrors `ctrl2`'s `d = 3072` L2-scale failure in `NB-EBR-PT-01` and is now locked in by [`test_riemannian_gradient_scale_invariance_d64_vs_d3072`](tests/test_nanbeige43_ebr_graft.py).

---

## 5. Custody, Verification & Recommended Next Steps

- **Sealed Cohort Custody:** `blc17_sealed_72_overlap = 0`, `nb_ebr_pt_01_sealed_confirm_64` strictly UNOPENED (`accessed = false`, `sha256 = 8c04eb7439c2f99f3a07dd4649da7f8d1d3057afade44913a392c3e2b82d0ea0`).
- **Next Steps (Zero Paid Cloud Spend Needed):**
  1. Multi-seed confirmation (`3` seeds) of `arm1_ordinary_interpass_mlp` vs `arm2b_ebr_lm_only` on harder multi-constraint / multi-step reasoning tasks (e.g., deeper Stagecraft encounter/spool-gate chains, math/code verification) where `arm1` does not saturate in-distribution and where KL retention over longer training runs is tested harder.
  2. Test whether `arm2b`'s `~30%` KL-drift advantage compounds under **REI periodic adapter consolidation** across sequential tasks without catastrophic forgetting.
  3. Only request human approval to open `nb_ebr_pt_01_sealed_confirm_64` after multi-seed OOD confirmation.
